/*************************************************************************************

Grid physics library, www.github.com/paboyle/Grid

Source file: ./lib/qcd/hmc/integrators/Integrator.h

Copyright (C) 2015

Author: Azusa Yamaguchi <ayamaguc@staffmail.ed.ac.uk>
Author: Peter Boyle <paboyle@ph.ed.ac.uk>
Author: Guido Cossu <cossu@post.kek.jp>
Author: Curtis Taylor Peterson <curtistaylorpetersonwork@gmail.com>

This program is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 2 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License along
with this program; if not, write to the Free Software Foundation, Inc.,
51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

See the full license in the file "LICENSE" in the top level distribution
directory
*************************************************************************************/
			   /*  END LEGAL */
			   //--------------------------------------------------------------------
#ifndef INTEGRATOR_INCLUDED
#define INTEGRATOR_INCLUDED

#include <array>
#include <memory>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <utility>
#include <vector>

NAMESPACE_BEGIN(Grid);

class IntegratorParameters: Serializable {
public:
  GRID_SERIALIZABLE_CLASS_MEMBERS(IntegratorParameters,
				  std::string, name,      // name of the integrator
				  unsigned int, MDsteps,  // number of outer steps
				  RealD, trajL)           // trajectory length

  IntegratorParameters(int MDsteps_ = 10, RealD trajL_ = 1.0)
  : MDsteps(MDsteps_),
    trajL(trajL_) {};

  template <class ReaderClass, typename std::enable_if<isReader<ReaderClass>::value, int >::type = 0 >
  IntegratorParameters(ReaderClass & Reader)
  {
    std::cout << GridLogMessage << "Reading integrator\n";
    read(Reader, "Integrator", *this);
  }

  void print_parameters() const {
    std::cout << GridLogMessage << "[Integrator] Type               : " << name << std::endl;
    std::cout << GridLogMessage << "[Integrator] Trajectory length  : " << trajL << std::endl;
    std::cout << GridLogMessage << "[Integrator] Number of MD steps : " << MDsteps << std::endl;
    std::cout << GridLogMessage << "[Integrator] Step size          : " << trajL/MDsteps << std::endl;
  }
};

// MDevolve's displaced-force coefficients for cv*V + cg*[V,[T,V]] (see the
// MDevolve section below). approximateFGcoeff is Yin and Mawhinney (2012):
// x -> x + tg*F(x), kick tf*F there, restore x. approximateFGcoeff2 uses two
// such displacements to cancel the next order of the Taylor expansion.
inline std::pair<double, double> approximateFGcoeff(double cv, double cg)
{ return {cv, 2.0*cg/cv}; }

inline std::pair<std::array<double, 2>, std::array<double, 2>> approximateFGcoeff2(
  double cv,
  double cg,
  double b = 0.2
) {
  const double h = 2.0*cg/cv, a = (b*b+1.0)/(2.0*b);
  return {{cv*(1.0+a)/2.0, cv*(1.0-a)/2.0}, {h*(1.0+b)/(1.0+a), h*(1.0-b)/(1.0-a)}};
}

/*! @brief Class for Molecular Dynamics management */
template <class FieldImplementation_, class SmearingPolicy, class RepresentationPolicy>
class Integrator {
protected:
public:
  typedef FieldImplementation_ FieldImplementation;
  typedef typename FieldImplementation::Field MomentaField;  //for readability
  typedef typename FieldImplementation::Field Field;

  int levels;  // number of integration levels
  double t_U;  // Track time passing on each level and for U and for P
  std::vector<double> t_P;  

  MomentaField P;
  SmearingPolicy& Smearer;
  RepresentationPolicy Representations;
  IntegratorParameters Params;

  //Filters allow the user to manipulate the conjugate momentum, for example to freeze links in DDHMC
  //It is applied whenever the momentum is updated / refreshed
  //The default filter does nothing
  MomentumFilterBase<MomentaField> const* MomFilter;

  const ActionSet<Field, RepresentationPolicy> as;

  ActionSet<Field,RepresentationPolicy> LevelForces;
  
  // Displaced-force approximation to the force gradient: 1 selects
  // approximateFGcoeff, 2 selects approximateFGcoeff2 with approximateFGb.
  int approximateFGorder = 1;
  double approximateFGb = 0.2;
  
  //Get a pointer to a shared static instance of the "do-nothing" momentum filter to serve as a default
  static MomentumFilterBase<MomentaField> const* getDefaultMomFilter(){ 
    static MomentumFilterNone<MomentaField> filter;
    return &filter;
  }

  void update_P(Field& U, int level, double ep) 
  {
    t_P[level] += ep;
    update_P(P, U, level, ep);
    std::cout << GridLogIntegrator << "[" << level << "] P " << " dt " << ep << " : t_P " << t_P[level] << std::endl;
  }

  // Displaced-force approximation to b*V + c*[V,[T,V]], shared by both
  // ForceGradient and InterleavedIntegrator. Only b advances the clock.
  void update_P(Field& U, int level, double b, double c) {
    if (c == 0) {
      if (b != 0) update_P(U, level, b);
      return;
    }
    Field force(U.Grid()), shifted(U.Grid());
    force = Zero();
    update_P(force, U, level, 1.0);
    if (b != 0) {
      // Each displacement kicks by tf at the links moved by tg; the tf sum to b.
      std::vector<std::pair<double, double>> kicks;
      if (approximateFGorder == 2) {
        const auto [tf, tg] = approximateFGcoeff2(b, c, approximateFGb);
        kicks = {{tf[0], tg[0]}, {tf[1], tg[1]}};
      } else {
        GRID_ASSERT(approximateFGorder == 1);
        const auto [tf, tg] = approximateFGcoeff(b, c);
        kicks = {{tf, tg}};
      }
      for (const auto& [tf, tg] : kicks) {
        shifted = U;
        update_U(force, shifted, tg);
        update_P(shifted, level, tf);
      }
    } else {
      // Cancellation can leave a pure gradient. The centered force difference
      // gives 2c*DF.F + O(h^5), with c=O(h^3) and delta=O(h).
      double delta = std::cbrt(std::abs(c));
      for (int sign : {-1, 1}) {
        shifted = U;
        update_U(force, shifted, sign*delta);
        update_P(P, shifted, level, sign*c/delta);
      }
    }
    // The scratch updates bind these caches to shifted; restore the real field.
    Smearer.set_Field(U);
    Representations.update(U);
  }

  // to be used by the actionlevel class to iterate
  // over the representations
  struct _updateP 
  {
    template <class FieldType, class GF, class Repr>
    void operator()(std::vector<Action<FieldType>*> repr_set, Repr& Rep,
                    GF& Mom, GF& U, double ep) {
      for (int a = 0; a < repr_set.size(); ++a) {
        FieldType forceR(U.Grid());
        // Implement smearing only for the fundamental representation now
        repr_set.at(a)->deriv(Rep.U, forceR);
        GF force = Rep.RtoFundamentalProject(forceR);  // Ta for the fundamental rep
        Real force_abs = std::sqrt(norm2(force)/(U.Grid()->gSites()));
        std::cout << GridLogIntegrator << "Hirep Force average: " << force_abs << std::endl;
	Mom -= force * ep* HMC_MOMENTUM_DENOMINATOR;; 
      }
    }
  } update_P_hireps{};

 
  void update_P(MomentaField& Mom, Field& U, int level, double ep) {
    // input U actually not used in the fundamental case
    // Fundamental updates, include smearing

    GRID_ASSERT(as.size()==LevelForces.size());
    
    Field level_force(U.Grid()); level_force =Zero();
    for (int a = 0; a < as[level].actions.size(); ++a) {

      double start_full = usecond();
      Field force(U.Grid());
      conformable(U.Grid(), Mom.Grid());

      double start_force = usecond();

      MemoryManager::Print();
      as[level].actions.at(a)->deriv_timer_start();
      as[level].actions.at(a)->deriv(Smearer, force);  // deriv should NOT include Ta
      as[level].actions.at(a)->deriv_timer_stop();
      MemoryManager::Print();

      auto name = as[level].actions.at(a)->action_name();

      force = FieldImplementation::projectForce(force); // Ta for gauge fields
      double end_force = usecond();
      
      MomFilter->applyFilter(force);

      std::cout << GridLogIntegrator << " update_P : Level [" << level <<"]["<<a <<"] "<<name<<" dt "<<ep<<  std::endl;

      // track the total
      level_force = level_force+force;

      Real force_abs   = std::sqrt(norm2(force)/U.Grid()->gSites()); //average per-site norm.  nb. norm2(latt) = \sum_x norm2(latt[x]) 
      Real impulse_abs = force_abs * ep * HMC_MOMENTUM_DENOMINATOR;    

      Real force_max   = std::sqrt(maxLocalNorm2(force));
      Real impulse_max = force_max * ep * HMC_MOMENTUM_DENOMINATOR;    

      as[level].actions.at(a)->deriv_log(force_abs,force_max,impulse_abs,impulse_max);
      
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] dt           : " << ep <<" "<<name<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Force average: " << force_abs <<" "<<name<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Force max    : " << force_max <<" "<<name<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Fdt average  : " << impulse_abs <<" "<<name<<std::endl;
      std::cout << GridLogIntegrator<< "["<<level<<"]["<<a<<"] Fdt max      : " << impulse_max <<" "<<name<<std::endl;

      Mom -= force * ep* HMC_MOMENTUM_DENOMINATOR;; 
      double end_full = usecond();
      double time_full  = (end_full - start_full) / 1e3;
      double time_force = (end_force - start_force) / 1e3;
      std::cout << GridLogMessage << "["<<level<<"]["<<a<<"] P update elapsed time: " << time_full << " ms (force: " << time_force << " ms)"  << std::endl;

    }

    {
      // total force
      Real force_abs   = std::sqrt(norm2(level_force)/U.Grid()->gSites()); //average per-site norm.  nb. norm2(latt) = \sum_x norm2(latt[x]) 
      Real impulse_abs = force_abs * ep * HMC_MOMENTUM_DENOMINATOR;    

      Real force_max   = std::sqrt(maxLocalNorm2(level_force));
      Real impulse_max = force_max * ep * HMC_MOMENTUM_DENOMINATOR;    
      LevelForces[level].actions.at(0)->deriv_log(force_abs,force_max,impulse_abs,impulse_max);
    }

    // Force from the other representations
    as[level].apply(update_P_hireps, Representations, Mom, U, ep);

  }

  void update_U(Field& U, double ep) 
  {
    update_U(P, U, ep);

    t_U += ep;
    int fl = levels - 1;
    std::cout << GridLogIntegrator << "   " << "[" << fl << "] U " << " dt " << ep << " : t_U " << t_U << std::endl;
  }
  
  void update_U(MomentaField& Mom, Field& U, double ep) 
  {
    MomentaField MomFiltered(Mom.Grid());
    MomFiltered = Mom;
    MomFilter->applyFilter(MomFiltered);

    // exponential of Mom*U in the gauge fields case
    FieldImplementation::update_field(MomFiltered, U, ep);

    // Update the smeared fields, can be implemented as observer
    Smearer.set_Field(U);

    // Update the higher representations fields
    Representations.update(U);  // void functions if fundamental representation
  }

  virtual void step(Field& U, int level, int first, int last) = 0;

public:
  Integrator(GridBase* grid, IntegratorParameters Par,
             ActionSet<Field, RepresentationPolicy>& Aset,
             SmearingPolicy& Sm)
    : Params(Par),
      as(Aset),
      P(grid),
      levels(Aset.size()),
      Smearer(Sm),
      Representations(grid) 
  {
    t_P.resize(levels, 0.0);
    t_U = 0.0;
    // initialization of smearer delegated outside of Integrator

    //Default the momentum filter to "do-nothing"
    MomFilter = getDefaultMomFilter();

    for (int level = 0; level < as.size(); ++level) {
      int multiplier = as.at(level).multiplier;
      ActionLevel<Field, RepresentationPolicy> * Level = new ActionLevel<Field, RepresentationPolicy>(multiplier);
      Level->push_back(new EmptyAction<Field>); 
      LevelForces.push_back(*Level);
      // does it copy by value or reference??
      // - answer it copies by value, BUT the action level contains a reference that is NOT updated.
      // Unsafe code in Guido's area
    }
  };

  virtual ~Integrator()
  {
    // Pain in the ass to clean up the Level pointers
    // Guido's design is at fault as per comment above in constructor
  }

  virtual std::string integrator_name() = 0;
  
  //Set the momentum filter allowing for manipulation of the conjugate momentum
  void setMomentumFilter(const MomentumFilterBase<MomentaField> &filter){
    MomFilter = &filter;
  }

  //Access the conjugate momentum
  const MomentaField & getMomentum() const{ return P; }
  

  void reset_timer(void)
  {
    GRID_ASSERT(as.size()==LevelForces.size());
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
        as[level].actions.at(actionID)->reset_timer();
      }
      int actionID=0;
      GRID_ASSERT(LevelForces.at(level).actions.size()==1);
      LevelForces.at(level).actions.at(actionID)->reset_timer();
    }
  }
  void print_timer(void)
  {
    std::cout << GridLogMessage << ":::::::::::::::::::::::::::::::::::::::::" << std::endl;
    std::cout << GridLogMessage << " Refresh cumulative timings "<<std::endl;
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage 
		  << as[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] "
		  << as[level].actions.at(actionID)->refresh_us*1.0e-6<<" s"<< std::endl;
      }
    }
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    std::cout << GridLogMessage << " Action cumulative timings "<<std::endl;
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage 
		  << as[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] "
		  << as[level].actions.at(actionID)->S_us*1.0e-6<<" s"<< std::endl;
      }
    }
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    std::cout << GridLogMessage << " Force cumulative timings "<<std::endl;
    std::cout << GridLogMessage << "------------------------- "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage 
		  << as[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] "
		  << as[level].actions.at(actionID)->deriv_us*1.0e-6<<" s"<< std::endl;
      }
    }
    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    std::cout << GridLogMessage << " Dslash counts "<<std::endl;
    std::cout << GridLogMessage << "------------------------- "<<std::endl;
    uint64_t full, partial, dirichlet;
    DslashGetCounts(dirichlet,partial,full);
    std::cout << GridLogMessage << " Full BCs               : "<<full<<std::endl;
    std::cout << GridLogMessage << " Partial dirichlet BCs  : "<<partial<<std::endl;
    std::cout << GridLogMessage << " Dirichlet BCs          : "<<dirichlet<<std::endl;

    std::cout << GridLogMessage << "--------------------------- "<<std::endl;
    std::cout << GridLogMessage << " Force average size "<<std::endl;
    std::cout << GridLogMessage << "------------------------- "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage 
		  << as[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] :\n\t\t "
		  <<" force max " << as[level].actions.at(actionID)->deriv_max_average()
		  <<" norm "      << as[level].actions.at(actionID)->deriv_norm_average()
		  <<" Fdt max  "  << as[level].actions.at(actionID)->Fdt_max_average()
		  <<" Fdt norm "  << as[level].actions.at(actionID)->Fdt_norm_average()
		  <<" calls "     << as[level].actions.at(actionID)->deriv_num
		  << std::endl;
      }
      int actionID=0;
      std::cout << GridLogMessage 
		  << LevelForces[level].actions.at(actionID)->action_name()
		  <<"["<<level<<"]["<< actionID<<"] :\n\t\t "
		  <<" force max " << LevelForces[level].actions.at(actionID)->deriv_max_average()
		  <<" norm "      << LevelForces[level].actions.at(actionID)->deriv_norm_average()
		  <<" Fdt max  "  << LevelForces[level].actions.at(actionID)->Fdt_max_average()
		  <<" Fdt norm "  << LevelForces[level].actions.at(actionID)->Fdt_norm_average()
		  <<" calls "     << LevelForces[level].actions.at(actionID)->deriv_num
		  << std::endl;
    }
    std::cout << GridLogMessage << ":::::::::::::::::::::::::::::::::::::::::"<< std::endl;
  }
  
  void print_parameters()
  {
    std::cout << GridLogMessage << "[Integrator] Name : "<< integrator_name() << std::endl;
    Params.print_parameters();
  }

  void print_actions()
  {
    std::cout << GridLogMessage << ":::::::::::::::::::::::::::::::::::::::::" << std::endl;
    std::cout << GridLogMessage << "[Integrator] Action summary: "<<std::endl;
    for (int level = 0; level < as.size(); ++level) {
      std::cout << GridLogMessage << "[Integrator] ---- Level: "<< level << std::endl;
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage << "["<< as[level].actions.at(actionID)->action_name() << "] ID: " << actionID << std::endl;
	std::cout << as[level].actions.at(actionID)->LogParameters();
      }
    }
    std::cout << " [Integrator] Total Force loggers: "<< LevelForces.size() <<std::endl;
    for (int level = 0; level < LevelForces.size(); ++level) {
      std::cout << GridLogMessage << "[Integrator] ---- Level: "<< level << std::endl;
      for (int actionID = 0; actionID < LevelForces[level].actions.size(); ++actionID) {
	std::cout << GridLogMessage << "["<< LevelForces[level].actions.at(actionID)->action_name() << "] ID: " << actionID << std::endl;
      }
    }
    std::cout << GridLogMessage << ":::::::::::::::::::::::::::::::::::::::::"<< std::endl;
  }

  void reverse_momenta()
  {
    P *= -1.0;
  }

  // to be used by the actionlevel class to iterate
  // over the representations
  struct _refresh {
    template <class FieldType, class Repr>
    void operator()(std::vector<Action<FieldType>*> repr_set, Repr& Rep, GridSerialRNG & sRNG, GridParallelRNG& pRNG) {
      for (int a = 0; a < repr_set.size(); ++a){
        repr_set.at(a)->refresh(Rep.U, sRNG, pRNG);
      
	std::cout << GridLogDebug << "Hirep refreshing pseudofermions" << std::endl;
      }
    }
  } refresh_hireps{};

  // Initialization of momenta and actions
  void refresh(Field& U,  GridSerialRNG & sRNG, GridParallelRNG& pRNG) 
  {
    GRID_ASSERT(P.Grid() == U.Grid());
    std::cout << GridLogIntegrator << "Integrator refresh" << std::endl;

    std::cout << GridLogIntegrator << "Generating momentum" << std::endl;
    FieldImplementation::generate_momenta(P, sRNG, pRNG);

    // Update the smeared fields, can be implemented as observer
    // necessary to keep the fields updated even after a reject
    // of the Metropolis
    std::cout << GridLogIntegrator << "Updating smeared fields" << std::endl;
    Smearer.set_Field(U);
    // Set the (eventual) representations gauge fields

    std::cout << GridLogIntegrator << "Updating representations" << std::endl;
    Representations.update(U);

    // The Smearer is attached to a pointer of the gauge field
    // automatically gets the correct field
    // whether or not has been accepted in the previous sweep
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
        // get gauge field from the SmearingPolicy and
        // based on the boolean is_smeared in actionID
	auto name = as[level].actions.at(actionID)->action_name();
        std::cout << GridLogMessage << "refresh [" << level << "][" << actionID << "] "<<name << std::endl;

	as[level].actions.at(actionID)->refresh_timer_start();
        as[level].actions.at(actionID)->refresh(Smearer, sRNG, pRNG);
	as[level].actions.at(actionID)->refresh_timer_stop();

      }

      // Refresh the higher representation actions
      as[level].apply(refresh_hireps, Representations, sRNG, pRNG);
    }

  }

  // to be used by the actionlevel class to iterate
  // over the representations
  struct _S {
    template <class FieldType, class Repr>
    void operator()(std::vector<Action<FieldType>*> repr_set, Repr& Rep, int level, RealD& H) {
      
      for (int a = 0; a < repr_set.size(); ++a) {
        RealD Hterm = repr_set.at(a)->S(Rep.U);
        std::cout << GridLogMessage << "S Level " << level << " term " << a << " H Hirep = " << Hterm << std::endl;
        H += Hterm;

      }
    }
  } S_hireps{};

  // Calculate action
  RealD S(Field& U) 
  {  // here also U not used

    GRID_ASSERT(as.size()==LevelForces.size());
    std::cout << GridLogIntegrator << "Integrator action\n";

    RealD H = - FieldImplementation::FieldSquareNorm(P)/HMC_MOMENTUM_DENOMINATOR; // - trace (P*P)/denom

    RealD Hterm;

    // Actions
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {

	MemoryManager::Print();
        // get gauge field from the SmearingPolicy and
        // based on the boolean is_smeared in actionID
        std::cout << GridLogMessage << "S [" << level << "][" << actionID << "] action eval " << std::endl;
	        as[level].actions.at(actionID)->S_timer_start();
        Hterm = as[level].actions.at(actionID)->S(Smearer);
   	        as[level].actions.at(actionID)->S_timer_stop();
        std::cout << GridLogMessage << "S [" << level << "][" << actionID << "] H = " << Hterm << std::endl;
        H += Hterm;
	MemoryManager::Print();

      }
      as[level].apply(S_hireps, Representations, level, H);
    }

    return H;
  }

  struct _Sinitial {
    template <class FieldType, class Repr>
    void operator()(std::vector<Action<FieldType>*> repr_set, Repr& Rep, int level, RealD& H) {
      
      for (int a = 0; a < repr_set.size(); ++a) {

        RealD Hterm = repr_set.at(a)->Sinitial(Rep.U);

        std::cout << GridLogMessage << "Sinitial Level " << level << " term " << a << " H Hirep = " << Hterm << std::endl;
        H += Hterm;

      }
    }
  } Sinitial_hireps{};

  RealD Sinitial(Field& U) 
  {  // here also U not used

    std::cout << GridLogIntegrator << "Integrator initial action\n";

    RealD H = - FieldImplementation::FieldSquareNorm(P)/HMC_MOMENTUM_DENOMINATOR; // - trace (P*P)/denom

    RealD Hterm;

    // Actions
    for (int level = 0; level < as.size(); ++level) {
      for (int actionID = 0; actionID < as[level].actions.size(); ++actionID) {
        // get gauge field from the SmearingPolicy and
        // based on the boolean is_smeared in actionID
        std::cout << GridLogMessage << "S [" << level << "][" << actionID << "] action eval " << std::endl;

	as[level].actions.at(actionID)->S_timer_start();
        Hterm = as[level].actions.at(actionID)->S(Smearer);
	as[level].actions.at(actionID)->S_timer_stop();

        std::cout << GridLogMessage << "S [" << level << "][" << actionID << "] H = " << Hterm << std::endl;
        H += Hterm;
      }
      as[level].apply(Sinitial_hireps, Representations, level, H);
    }

    return H;
  }

  
  void integrate(Field& U) 
  {
    // reset the clocks
    t_U = 0;
    for (int level = 0; level < as.size(); ++level) {
      t_P[level] = 0;
    }

    for (int stp = 0; stp < Params.MDsteps; ++stp) {  // MD step
      int first_step = (stp == 0);
      int last_step = (stp == Params.MDsteps - 1);
      this->step(U, 0, first_step, last_step);
    }

    // Check the clocks all match on all levels
    for (int level = 0; level < as.size(); ++level) {
      GRID_ASSERT(fabs(t_U - t_P[level]) < 1.0e-6);  // must be the same
      std::cout << GridLogIntegrator << " times[" << level << "]= " << t_P[level] << " " << t_U << std::endl;
    }

    FieldImplementation::Project(U);

    // and that we indeed got to the end of the trajectory
    GRID_ASSERT(fabs(t_U - Params.trajL) < 1.0e-6);

  }

};

/**
 * @brief Generic composition and interleaving of molecular dynamics integrators
 * @author Xiao-Yong Jin (MDevolve), Curtis Taylor Peterson (Grid adaptation)
 * @details
 * C++ adaptation of Xiao-Yong Jin's MDevolve for composing integrators from
 * weighted updates. The implementation names the shared primitive explicitly
 * and uses a recursive cursor in place of Nim's interruption machinery.
 *
 * References:
 * * MDevolve: https://github.com/jxy/MDevolve
 * * MDevolve implementation: https://github.com/jxy/MDevolve/blob/master/src/mdevolve.nim
 *
 * Acknowledgements:
 *   The updater dependencies and fusion, serial composition, shared-step
 *   normalization, signed tie-breaking, and formula factories are adapted
 *   directly from Xiao-Yong Jin's MDevolve. The original MIT notice below
 *   applies to this adapted section.
 */

/*************************************************************************************
Copyright (c) 2018-2020 Xiao-Yong Jin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*************************************************************************************/

struct Updater {
  std::vector<double> pending;
  std::function<void(const std::vector<double>&)> run;

  Updater(
    unsigned components, 
    std::function<void(const std::vector<double>&)> f
  ): pending(components, 0), run(f) {}

  void finish()
  { for (double t : pending) if (t != 0) { run(pending); for (double& w : pending) w = 0; return; } }
};

struct IntegratorScheme;
struct Stage { IntegratorScheme* integrator; double coefficient; };

struct IntegratorScheme {
  Updater* updater = nullptr;
  unsigned component = 0, power = 1, steps = 1, order = 0; // order: MDevolve's, for CreutzGocksch
  std::vector<Updater*> needs;
  std::vector<Stage> stages;
  std::size_t cursor = 0;

  IntegratorScheme(
    Updater& u, 
    unsigned slot, 
    std::initializer_list<Updater*> dependencies,
    unsigned time_power = 1
  ): updater(&u), component(slot), power(time_power), needs(dependencies) { }

  IntegratorScheme(std::vector<Stage> sequence, unsigned n = 1, unsigned q = 0):
    steps(n), order(q), stages(std::move(sequence)) { }

  Stage evolve(double t, IntegratorScheme* shared = nullptr) {
    if (this == shared) { if (cursor++ == 0) return {this,t}; } 
    else if (updater) 
    { if (t != 0) { for (auto* u : needs) u->finish(); updater->pending[component] += t; } return {}; } 
    else if (t != 0) {
      const double dt = t / steps;
      for (; cursor < steps * stages.size(); ++cursor) {
        auto stage = stages[cursor % stages.size()];
        double weight = stage.coefficient * dt;
        auto& child = *stage.integrator;

        if (child.updater) {
          for (unsigned k = 1; k < child.power; ++k) weight *= dt;
          if (&child == shared) { ++cursor; return {&child, weight}; }
        }
        auto update = child.evolve(weight, shared);
        if (update.integrator) { return update; }
    } }
    cursor = 0;
    return { };
  }

  void finish() 
  { if (updater) { updater->finish(); } else { for (auto s : stages) { s.integrator->finish(); } } }

  double absolute_scale(const IntegratorScheme& shared) const {
    double result = 0;
    if (this == &shared) { return 1; }
    for (auto s : stages) { result += std::abs(s.coefficient) * s.integrator->absolute_scale(shared); }
    return result;
  }
};

// MDevolve's shared-update coordinator. The caller names the shared primitive
// explicitly. Other updates in different branches must commute.
struct Parallel {
  struct Branch {
    IntegratorScheme* integrator;
    double scale, remaining = 0, progress = 0;
    bool active = false;

    void advance(double t, IntegratorScheme& shared) {
      auto s = integrator->evolve(t, &shared);
      active = s.integrator != nullptr;
      remaining = s.coefficient;
      progress = std::abs(remaining / scale);
    }
  };

  IntegratorScheme& shared;
  std::vector<Branch> branches;
  double tolerance = 1e-12;

  Parallel(IntegratorScheme& common, const std::vector<IntegratorScheme*>& list): shared(common) 
  { set_branches(list); }

  void add(IntegratorScheme& branch) { branches.push_back({&branch,branch.absolute_scale(shared)}); }

  void set_branches(const std::vector<IntegratorScheme*>& list) 
  { branches.clear(); for (auto* branch : list) add(*branch); }

  void evolve(double t) {
    for (auto& b : branches) b.advance(t, shared);
    while (true) {
      Branch* first = nullptr;

      for (int i = int(branches.size()) - 1; i >= 0; --i) {
        auto& b = branches[i];
        if (b.active && (!first || b.progress < first->progress - tolerance ||
            (b.progress < first->progress + tolerance &&
             b.remaining < first->remaining + tolerance))) first = &b;
      }

      if (!first) break;
      const double interval = first->remaining, progress = first->progress;
      shared.evolve(interval);
      for (auto& b : branches) if (b.active) {
        b.remaining -= interval;
        b.progress = std::abs(b.progress - progress);
        if (std::abs(b.remaining) < tolerance) b.remaining = 0;
        if (b.progress < tolerance) b.progress = 0;
        if (b.remaining == 0 && b.progress == 0) b.advance(t, shared);
    } }
  }

  void finish() { for (auto& b : branches) b.integrator->finish(); }
};

// Formula factories are separate from evolution. Arguments are named,
// caller-owned integrators; A or B may themselves be serial compositions.
// These constants are also used by Grid's existing integrator classes.
constexpr double omelyan2_lambda = 0.1931833275037836;
constexpr double force_gradient_lambda = 1.0/6;
constexpr double force_gradient_chi = 1.0/72;

inline IntegratorScheme leapfrog(IntegratorScheme& A, IntegratorScheme& B, unsigned steps = 1) 
{ return IntegratorScheme({{&A, 0.5}, {&B, 1.0}, {&A, 0.5}}, steps, 2); }

inline IntegratorScheme omelyan2(
  IntegratorScheme& A, 
  IntegratorScheme& B, 
  unsigned steps = 1,
  double lambda = omelyan2_lambda) 
{ return IntegratorScheme({{&A, lambda}, {&B, 0.5}, {&A, 1-2*lambda}, {&B, 0.5}, {&A, lambda}}, steps, 2); }

inline IntegratorScheme force_gradient4(
  IntegratorScheme& T, 
  IntegratorScheme& V, 
  IntegratorScheme& G,
  unsigned steps = 1
) { 
  return IntegratorScheme(
    {
      {&V, force_gradient_lambda}, 
      {&T, 0.5},
      {&V, 1-2*force_gradient_lambda}, 
      {&G, force_gradient_chi},
      {&T, 0.5}, 
      {&V, force_gradient_lambda}
    },
    steps,
    4
  );
}

inline IntegratorScheme triple_jump(IntegratorScheme& S, unsigned order, unsigned steps = 1) {
  const double a = 1 / (2 - std::pow(2.0, 1.0/(order+1)));
  return IntegratorScheme({{&S,a}, {&S,1-2*a}, {&S,a}}, steps, order+2);
}

// Ports of MDevolve's formula factories under QEX's names (mkOmelyan2MN is
// Omelyan2MN). Coefficients and stage orders are MDevolve's. Gradient versions
// take G, the force gradient of V (MDevolve's V.forceGradient). mkLeapFrog is
// leapfrog above, because LeapFrog already names a Grid integrator class.

inline IntegratorScheme Omelyan2MN(
  IntegratorScheme& T,
  IntegratorScheme& V,
  unsigned steps = 1,
  double lambda = 0.1931833275037836
) {
  // Omelyan et. al. (2003), equation (31)
  return IntegratorScheme({{&T, lambda}, {&V, 0.5}, {&T, 1.0-2*lambda}, {&V, 0.5}, {&T, lambda}}, steps, 2);
}

inline IntegratorScheme SW92(IntegratorScheme& T, IntegratorScheme& V, unsigned steps = 1)
{ return Omelyan2MN(T, V, steps, 1.0/6.0); } // Sexton & Weingarten (1992), TVTVT

inline IntegratorScheme Omelyan4MN4FP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  unsigned steps = 1,
  double rho = 0.1786178958448091,
  double theta = -0.06626458266981843,
  double lambda = 0.7123418310626056
) {
  // 4th order minimum norm, 4 force evaluation, position version.
  // Omelyan et. al. (2003), equation (58) and (62)
  return IntegratorScheme({
    {&T, rho}, {&V, lambda}, {&T, theta}, {&V, 0.5-lambda}, {&T, 1.0-2*(theta+rho)},
    {&V, 0.5-lambda}, {&T, theta}, {&V, lambda}, {&T, rho}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN5FV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  unsigned steps = 1,
  double rho = 0.2539785108410595,
  double theta = -0.03230286765269967,
  double vartheta = 0.08398315262876693,
  double lambda = 0.6822365335719091
) {
  // 4th order minimum norm, 5 force evaluation, velocity version.
  // Omelyan et. al. (2003), equation (63) and (71)
  return IntegratorScheme({
    {&V, vartheta}, {&T, rho}, {&V, lambda}, {&T, theta}, {&V, 0.5-(lambda+vartheta)},
    {&T, 1.0-2*(theta+rho)},
    {&V, 0.5-(lambda+vartheta)}, {&T, theta}, {&V, lambda}, {&T, rho}, {&V, vartheta}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN5FP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  unsigned steps = 1,
  double rho = 0.2750081212332419,
  double theta = -0.1347950099106792,
  double vartheta = -0.08442961950707149,
  double lambda = 0.3549000571574260
) {
  // 4th order minimum norm, 5 force evaluation, position version.
  // Omelyan et. al. (2003), equation (72) and (80)
  return IntegratorScheme({
    {&T, rho}, {&V, vartheta}, {&T, theta}, {&V, lambda}, {&T, 0.5-(theta+rho)},
    {&V, 1.0-2.0*(lambda+vartheta)},
    {&T, 0.5-(theta+rho)}, {&V, lambda}, {&T, theta}, {&V, vartheta}, {&T, rho}
  }, steps, 4);
}

inline IntegratorScheme Omelyan6MN7FV(IntegratorScheme& T, IntegratorScheme& V, unsigned steps = 1) {
  // 6th order minimum norm, 7 force evaluation, velocity version.
  // Omelyan et. al. (2003), equation (83)
  const double a[] = {0.2465881872786138, 0.6047073875057809, -0.4009869039788007, 0.09938265838881204};
  const double b[] = {0.08333333333333333, 0.3977675859548440, -0.03933369314462574, 0.05823277385644840};
  std::vector<Stage> stages;
  for (int i = 0; i < 4; ++i) { stages.push_back({&V, b[i]}); stages.push_back({&T, a[i]}); }
  stages.push_back({&V, b[3]});
  for (int i = 2; i >= 0; --i) { stages.push_back({&T, a[i]}); stages.push_back({&V, b[i]}); }
  return IntegratorScheme(stages, steps, 6);
}

inline IntegratorScheme Omelyan4MN2F2GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1,
  double xi = -17.0/18000.0
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 2 force evaluation, 2 gradient evaluation, velocity version.
  // Omelyan et. al. (2002), equation (30) and (35). Omelyan et. al. (2003), equation (28).
  const double lambda = 1.0/6.0, chi = 1.0/12.0 - 2.0*xi - 0.5*lambda*(1.0-lambda);
  return IntegratorScheme({
    {&V, lambda}, {&G, xi}, {&T, 0.5}, {&V, 1.0-2.0*lambda}, {&G, chi}, {&T, 0.5}, {&G, xi}, {&V, lambda}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN2F1GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 2 force evaluation, 1 gradient evaluation, velocity version.
  // Omelyan et. al. (2003), equation (29). Omelyan4MN2F2GV with 1 gradient evaluation.
  const double lambda = 1.0/6.0, chi = 1.0/12.0 - 0.5*lambda*(1.0-lambda);
  return IntegratorScheme({
    {&V, lambda}, {&T, 0.5}, {&V, 1.0-2.0*lambda}, {&G, chi}, {&T, 0.5}, {&V, lambda}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN3F3GP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1,
  double lambda = 0.2825633404177051,
  double chi = 0.003035236056708454
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 3 force evaluation, 3 gradient evaluation, position version.
  // Omelyan et. al. (2003), equation (40), (41), and (42).
  const double theta = 0.5 - 1.0 / std::sqrt(24.0 * lambda);
  const double xi = (1.0 - 12.0*chi - std::sqrt(6.0 * lambda) * (1.0 - lambda)) / 24.0;
  return IntegratorScheme({
    {&T, theta}, {&V, lambda}, {&G, xi}, {&T, 0.5-theta},
    {&V, 1.0-2.0*lambda}, {&G, chi},
    {&T, 0.5-theta}, {&G, xi}, {&V, lambda}, {&T, theta}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN3F2GP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1,
  double lambda = 0.3152315246820299
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 3 force evaluation, 2 gradient evaluation, position version.
  // Omelyan et. al. (2003), equation (43).
  const double theta = 0.5 - 1.0 / std::sqrt(24.0 * lambda);
  const double xi = (1.0 - std::sqrt(6.0 * lambda) * (1.0 - lambda)) / 24.0;
  return IntegratorScheme({
    {&T, theta}, {&V, lambda}, {&G, xi}, {&T, 0.5-theta},
    {&V, 1.0-2.0*lambda},
    {&T, 0.5-theta}, {&G, xi}, {&V, lambda}, {&T, theta}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN3F1GP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1,
  double lambda = 0.2470939580390842
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 3 force evaluation, 1 gradient evaluation, position version.
  // Omelyan et. al. (2002), equation (38), (40), and (42). Omelyan et. al. (2003), equation (44)
  const double theta = 0.5 - 1.0 / std::sqrt(24.0 * lambda);
  const double chi = (1.0 - std::sqrt(6.0 * lambda) * (1.0 - lambda)) / 12.0;
  return IntegratorScheme({
    {&T, theta}, {&V, lambda}, {&T, 0.5-theta},
    {&V, 1.0-2.0*lambda}, {&G, chi},
    {&T, 0.5-theta}, {&V, lambda}, {&T, theta}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN3F3GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1,
  double theta = 0.2728983001988755,
  double chi = 0.002960781208329478
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 3 force evaluation, 3 gradient evaluation, velocity version.
  // Omelyan et. al. (2003), equation (34), (35), and (36).
  const double lambda = (6.0 + 1.0 / (theta*(theta-1.0))) / 12.0, t1 = theta-1.0;
  const double xi = - (6.0 + 288.0*chi - 1.0 / (theta*t1*t1)) / 288.0;
  return IntegratorScheme({
    {&V, lambda}, {&G, xi}, {&T, theta}, {&V, 0.5-lambda}, {&G, chi},
    {&T, 1-2.0*theta},
    {&G, chi}, {&V, 0.5-lambda}, {&T, theta}, {&G, xi}, {&V, lambda}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN3F2GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1,
  double theta = 0.2813980611667719
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 3 force evaluation, 2 gradient evaluation, velocity version.
  // Omelyan et. al. (2003), equation (37)
  const double lambda = (6.0 + 1.0 / (theta*(theta-1.0))) / 12.0, t1 = theta-1.0;
  const double chi = (1.0 - 6.0*theta*(1.0-theta*(2.0-theta)))/(288.0*t1*t1*theta);
  return IntegratorScheme({
    {&V, lambda}, {&T, theta}, {&V, 0.5-lambda}, {&G, chi},
    {&T, 1-2.0*theta},
    {&G, chi}, {&V, 0.5-lambda}, {&T, theta}, {&V, lambda}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN3F1GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1,
  double theta = 0.2409202729169543
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 3 force evaluation, 1 gradient evaluation, velocity version.
  // Omelyan et. al. (2002), equation (39) and (44). Omelyan et. al. (2003), equation (38)
  return Omelyan4MN3F3GV(T, V, G, steps, theta, 0);
}

inline IntegratorScheme Omelyan4MN4F2GVG(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 4 force evaluation, 1 gradient evaluation, velocity (gradient) version.
  // Omelyan et. al. (2003), equation (48) and (53).
  const double theta = 0.1921125277429464, vartheta = 0.05851872613455621, lambda = 0.2852162240687091;
  const double chi = 0.002427475259663050, mu = 0.0004339598806816256;
  return IntegratorScheme({
    {&V, vartheta}, {&G, mu}, {&T, theta}, {&V, lambda},
    {&T, 0.5-theta},
    {&V, 1.0-2.0*(lambda+vartheta)}, {&G, chi},
    {&T, 0.5-theta},
    {&V, lambda}, {&T, theta}, {&G, mu}, {&V, vartheta}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN4F2GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 4 force evaluation, 1 gradient evaluation, velocity version.
  // Omelyan et. al. (2003), equation (48) and (54). Cf. Omelyan4MN4F2GVG
  const double theta = 0.2189286596427438, vartheta = 0.06840805970727767, lambda = 0.3109406355938166;
  const double xi = 0.001602503681334363;
  return IntegratorScheme({
    {&V, vartheta}, {&T, theta}, {&V, lambda}, {&G, xi},
    {&T, 0.5-theta},
    {&V, 1.0-2.0*(lambda+vartheta)},
    {&T, 0.5-theta},
    {&G, xi}, {&V, lambda}, {&T, theta}, {&V, vartheta}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN5F2GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 5 force evaluation, 2 gradient evaluation, velocity version.
  // Omelyan et. al. (2003), equation (63) and (68)
  const double rho = 0.2029270564692829, theta = 0.1926052063353027, vartheta = 0.06668876199434440;
  const double lambda = 0.2620356629687677, xi = 0.001042387551227681;
  return IntegratorScheme({
    {&V, vartheta}, {&T, rho}, {&V, lambda}, {&G, xi},
    {&T, theta}, {&V, 0.5-(lambda+vartheta)},
    {&T, 1.0-2*(theta+rho)},
    {&V, 0.5-(lambda+vartheta)}, {&T, theta},
    {&G, xi}, {&V, lambda}, {&T, rho}, {&V, vartheta}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN5F1GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 5 force evaluation, 1 gradient evaluation, velocity version.
  // Omelyan et. al. (2003), equation (63) and (70)
  const double rho = 0.2797644436188271, theta = -0.001180329820696323, vartheta = 0.08010998355755116;
  const double lambda = -2.0220148671481104, mu = 0.0003098750751031143;
  return IntegratorScheme({
    {&V, vartheta}, {&G, mu}, {&T, rho}, {&V, lambda},
    {&T, theta}, {&V, 0.5-(lambda+vartheta)},
    {&T, 1.0-2*(theta+rho)},
    {&V, 0.5-(lambda+vartheta)}, {&T, theta},
    {&V, lambda}, {&T, rho}, {&G, mu}, {&V, vartheta}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN5F2GP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 5 force evaluation, 2 gradient evaluation, position version.
  // Omelyan et. al. (2003), equation (72) and (78)
  const double rho = 0.06419108866816235, theta = 0.1919807940455741, vartheta = 0.1518179640276466;
  const double lambda = 0.2158369476787619, xi = 0.0009628905212024874;
  return IntegratorScheme({
    {&T, rho}, {&V, vartheta}, {&T, theta}, {&V, lambda}, {&G, xi},
    {&T, 0.5-(theta+rho)},
    {&V, 1.0-2.0*(lambda+vartheta)},
    {&T, 0.5-(theta+rho)},
    {&G, xi}, {&V, lambda}, {&T, theta}, {&V, vartheta}, {&T, rho}
  }, steps, 4);
}

inline IntegratorScheme Omelyan4MN5F1GP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 4.
  // Minimum norm, 5 force evaluation, 1 gradient evaluation, position version.
  // Omelyan et. al. (2003), equation (72) and (79)
  const double rho = 0.1255768596433302, theta = -0.002407093745014925, vartheta = -0.8938074259467744;
  const double lambda = 1.1758501877269955, chi = 0.002952744354631969;
  return IntegratorScheme({
    {&T, rho}, {&V, vartheta}, {&T, theta}, {&V, lambda},
    {&T, 0.5-(theta+rho)},
    {&V, 1.0-2.0*(lambda+vartheta)}, {&G, chi},
    {&T, 0.5-(theta+rho)},
    {&V, lambda}, {&T, theta}, {&V, vartheta}, {&T, rho}
  }, steps, 4);
}

inline IntegratorScheme Omelyan6MN5F5GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 6.
  // Minimum norm, 5 force evaluation, 5 gradient evaluation, velocity version.
  // Omelyan et. al. (2003), equation (63) and (64)
  const double rho = 0.5309910490348568, theta = -0.2573883543804353, vartheta = 0.08281492492827128;
  const double lambda = 0.008354543940755644, xi = -0.0002401600937577623;
  const double chi = 0.004267631995107088, mu = -0.0001633190022736910;
  return IntegratorScheme({
    {&V, vartheta}, {&G, mu}, {&T, rho}, {&V, lambda}, {&G, xi},
    {&T, theta}, {&V, 0.5-(lambda+vartheta)}, {&G, chi},
    {&T, 1.0-2*(theta+rho)},
    {&G, chi}, {&V, 0.5-(lambda+vartheta)}, {&T, theta},
    {&G, xi}, {&V, lambda}, {&T, rho}, {&G, mu}, {&V, vartheta}
  }, steps, 6);
}

inline IntegratorScheme Omelyan6MN5F4GV(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 6.
  // Minimum norm, 5 force evaluation, 4 gradient evaluation, velocity version.
  // Omelyan et. al. (2003), equation (63) and (64)
  const double s = std::sqrt(5.0), t = std::sqrt(50.0+22.0*s);
  const double rho = (1.0 + 1.0/s)/2.0, theta = -1.0/s, vartheta = 1.0/12.0, lambda = 5.0/12.0 - t/24.0;
  const double xi = (15.0+5.0*s)/1152.0 - t*(1.0/2880.0 + s/1152.0);
  const double chi = -(11.0+5.0*s)/1152.0 + t*(1.0/2880.0 + s/1152.0);
  return IntegratorScheme({
    {&V, vartheta}, {&T, rho}, {&V, lambda}, {&G, xi},
    {&T, theta}, {&V, 0.5-(lambda+vartheta)}, {&G, chi},
    {&T, 1.0-2*(theta+rho)},
    {&G, chi}, {&V, 0.5-(lambda+vartheta)}, {&T, theta},
    {&G, xi}, {&V, lambda}, {&T, rho}, {&V, vartheta}
  }, steps, 6);
}

inline IntegratorScheme Omelyan6MN5F5GP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 6.
  // Omelyan et. al. (2003), equation (72) and (73).
  const double rho = 0.1098059301577147, theta = 0.4828099940251012, vartheta = 0.2693816517677854;
  const double lambda = 0.07611936345860829, xi = -0.001803378129376054;
  const double chi = 0.01083650107661986, mu = 0.001011249349033012;
  return IntegratorScheme({
    {&T, rho}, {&V, vartheta}, {&G, mu}, {&T, theta}, {&V, lambda}, {&G, xi},
    {&T, 0.5-(theta+rho)},
    {&V, 1.0-2.0*(lambda+vartheta)}, {&G, chi},
    {&T, 0.5-(theta+rho)},
    {&G, xi}, {&V, lambda}, {&T, theta}, {&G, mu}, {&V, vartheta}, {&T, rho}
  }, steps, 6);
}

inline IntegratorScheme Omelyan6MN5F3GP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 6.
  // Omelyan et. al. (2002), equation (50) and (51). Omelyan et. al. (2003), equation (72) and (76).
  const double rho = 0.1097059723948682, theta = 0.4140632267310831, vartheta = 0.2693315848935301;
  const double lambda = 1.1319803486515564, chi = -0.01324638643416052, mu = 0.0008642161339706166;
  return IntegratorScheme({
    {&T, rho}, {&V, vartheta}, {&G, mu}, {&T, theta}, {&V, lambda}, {&T, 0.5-(theta+rho)},
    {&V, 1.0-2.0*(lambda+vartheta)}, {&G, chi},
    {&T, 0.5-(theta+rho)}, {&V, lambda}, {&T, theta}, {&G, mu}, {&V, vartheta}, {&T, rho}
  }, steps, 6);
}

inline IntegratorScheme Omelyan8S11F11GP(
  IntegratorScheme& T,
  IntegratorScheme& V,
  IntegratorScheme& G,
  unsigned steps = 1
) {
  // Force Gradient Integrator of order 8, Omelyan et. al. (2002), equation (53)
  const double a[] = { 4.1009674738801111928784693005080E-1, -3.4123345756052780489101697378499E-1,
                       2.5644714021068150492361761631743E-1,  2.7765273975812438394100476242641E-1,
                      -5.6926266869753773902939657321159E-1,  4.6629949890124853576794423820194E-1};
  const double b[] = { 4.8249309817414952912695842664785E-3,  1.7492394861090375603419001374207E-1,
                       2.9304366370957066164364546204288E-1,  4.7448940168459770284238136482511E-2,
                      -1.5299863411743974499219652320477E-3, -3.7422994259002571606842462603791E-2};
  const double c[] = { 1.4743936907797528364717244760736E-4,  2.3288450531932545357194967600155E-4,
                       6.1648659635535962497705619884752E-3, -1.2307516860831240716732016960034E-2,
                      -7.3296648559126385387017161643798E-5,  1.5295860994523744731993293847001E-2};
  std::vector<Stage> stages;
  for (int i = 0; i <= 5; ++i)
  { stages.push_back({&T, a[i]}); stages.push_back({&V, b[i]}); stages.push_back({&G, c[i]}); }
  stages.push_back({&T, a[5]});
  for (int i = 4; i >= 0; --i)
  { stages.push_back({&G, c[i]}); stages.push_back({&V, b[i]}); stages.push_back({&T, a[i]}); }
  return IntegratorScheme(stages, steps, 8);
}

inline IntegratorScheme CreutzGocksch(IntegratorScheme& S, unsigned steps = 1) {
  // A Triplet concatenation that construct an integrator of order K + 2,
  // from any self-adjoint integrotor of order K. Creutz and Gocksch, (1989)
  GRID_ASSERT(S.order > 0);
  const unsigned k = S.order;
  const double dk = 1.0 / (2.0 - std::pow(2.0, (1.0/double(k+1))));
  return IntegratorScheme({{&S, dk}, {&S, 1.0-2.0*dk}, {&S, dk}}, steps, k+2);
}

// Omelyan's symmetric compositions, S at d[0],...,d[n-1],...,d[0]. With
// middle, d[n] = 1 - 2*sum(d) is appended first.
inline IntegratorScheme OmelyanCK(
  IntegratorScheme& S,
  std::vector<double> d,
  bool middle,
  unsigned steps,
  unsigned order
) {
  if (middle) { double sum = 0; for (double x : d) sum += x; d.push_back(1.0-2.0*sum); }
  std::vector<Stage> stages;
  for (double x : d) stages.push_back({&S, x});
  for (int i = int(d.size())-2; i >= 0; --i) stages.push_back({&S, d[i]});
  return IntegratorScheme(stages, steps, order);
}

inline IntegratorScheme Omelyan8CK4P4(IntegratorScheme& S4, unsigned steps = 1) {
  // Omelyan 8th order composition scheme (Q = 8), using a 4th order integrator (K = 4), `S4`,
  // with 7 evaluations of the integrator (2P-1, for P = 4). Omelyan et. al. (2002), equation (61)
  return OmelyanCK(S4, {0.8461211474696757, 0.1580128458008567, -1.090206660543938, 1.172145334546811}, false, steps, 8);
}

inline IntegratorScheme Omelyan10CK4P7(IntegratorScheme& S4, unsigned steps = 1) {
  // Omelyan 10th order composition scheme (Q = 10), using a 4th order integrator (K = 4), `S4`,
  // with 13 evaluations of the integrator (2P-1, for P = 7). Omelyan et. al. (2002), equation (62)
  return OmelyanCK(S4, {
    0.80523995769578082326628169802782, -0.49193105914623101022388138864143,
    0.35449258654398460535529269988483, -0.69573922271140223803036463461997,
    0.39959538030329256359349977087819,  0.54979568601438452794128031563760
  }, true, steps, 10);
}

inline IntegratorScheme Omelyan12CK4P12(IntegratorScheme& S4, unsigned steps = 1) {
  // Omelyan 12th order composition scheme (Q = 12), using a 4th order integrator (K = 4), `S4`,
  // with 23 evaluations of the integrator (2P-1, for P = 12). Omelyan et. al. (2002), equation (62)
  return OmelyanCK(S4, {
    0.17385016093097855436061712858303,  0.53377479890712207949282653990842,
    0.12130138614668307673802291966495,  0.29650747033807195273440032505629,
   -0.59965999857335454018482312008233,  0.09043581286204437145871130429094,
   -0.43979146257635806886778748138962, -0.30251552922346495057010240779104,
    0.59895872989247982114545906953712,  0.31236416538275576151816280776696,
   -0.59081230769647833184090443445303
  }, true, steps, 12);
}

inline IntegratorScheme Omelyan10CK6P4(IntegratorScheme& S6, unsigned steps = 1) {
  // Omelyan 10th order composition scheme (Q = 10), using a 6th order integrator (K = 6), `S6`,
  // with 7 evaluations of the integrator (2P-1, for P = 4). Omelyan et. al. (2002), equation (68)
  return OmelyanCK(S6, {
    0.88480139304442862590773863625720, 0.11922404430206648052593264029266,
   -1.0677277516805770678518370004925
  }, true, steps, 10);
}

inline IntegratorScheme Omelyan12CK6P7(IntegratorScheme& S6, unsigned steps = 1) {
  // Omelyan 12th order composition scheme (Q = 12), using a 6th order integrator (K = 6), `S6`,
  // with 13 evaluations of the integrator (2P-1, for P = 7). Omelyan et. al. (2002), equation (70)
  return OmelyanCK(S6, {
    0.64725339206305240605385248392083,  0.44631941526959576960102601257986,
   -0.66447133641046221008529452937721, -0.58260619571844248816548809046510,
    0.64081619589013117205634311707157,  0.31805596598883340430918587031701
  }, true, steps, 12);
}

/**
 * @brief Grid adapter for the MDevolve-derived integrator core
 * @details
 * Action levels are independent groups; their multipliers count complete
 * branch periods per common step. The four-argument constructor uses OMF2.
 *
 * T, V[level], and G[level] are the drift, force, and force-gradient primitives.
 * Configure schemes, then call evolution.set_branches with the desired roots.
 * Keep referenced nodes at stable addresses; configure only between trajectories.
 */
template <class FieldImplementation_, class SmearingPolicy, class RepresentationPolicy>
class InterleavedIntegrator: public Integrator<FieldImplementation_, SmearingPolicy, RepresentationPolicy> {
private:
  typename FieldImplementation_::Field* current_U = nullptr;

public:
  Updater position, momentum;
  IntegratorScheme T;
  std::vector<IntegratorScheme> V, G, schemes;
  Parallel evolution;

public:
  InterleavedIntegrator(
    GridBase* grid,
    IntegratorParameters par,
    ActionSet<typename FieldImplementation_::Field, RepresentationPolicy>& actions,
    SmearingPolicy& smearing
  ):
    Integrator<FieldImplementation_, SmearingPolicy, RepresentationPolicy>(grid, par, actions, smearing),
    position(1, nullptr),
    momentum(2 * actions.size(), nullptr),
    T(position, 0, {&momentum}),
    evolution(T, { }) {
    position.run = [this](const std::vector<double>& dt) { this->update_U(*current_U, dt[0]); };

    momentum.run = [this](const std::vector<double>& kicks) {
      for (int level = 0; level < this->levels; ++level) {
        const double force = kicks[level];
        const double gradient = kicks[this->levels + level];
        this->update_P(*current_U, level, force, gradient);
      }
    };

    V.reserve(this->levels);
    G.reserve(this->levels);
    schemes.reserve(this->levels);

    for (unsigned level = 0; level < this->levels; ++level) {
      V.push_back(IntegratorScheme(momentum, level, {&position}));
      G.push_back(IntegratorScheme(momentum, this->levels + level, {&position}, 3));
    }

    for (unsigned level = 0; level < this->levels; ++level) {
      schemes.push_back(omelyan2(T, V[level], this->as[level].multiplier));
      evolution.add(schemes.back());
    }
  }

  InterleavedIntegrator(const InterleavedIntegrator&) = delete;
  std::string integrator_name() override { return "InterleavedIntegrator"; }

  void step(typename FieldImplementation_::Field& U, int, int, int last) override 
  { current_U = &U; evolution.evolve(this->Params.trajL / this->Params.MDsteps); if (last) evolution.finish(); }
};

NAMESPACE_END(Grid);

#endif  // INTEGRATOR_INCLUDED

