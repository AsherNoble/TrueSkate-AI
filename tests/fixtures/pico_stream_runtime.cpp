#include "hardware/pico_stream/runtime.h"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
using namespace pico_stream;
static bool allow(const State&,const Action&,void*) {return true;}
struct Backend {
  Executor& e;bool neutral=false,ready_=true,immediate=true;std::uint64_t now=0;
  bool ready()const{return ready_;}
  bool neutral_confirmed()const{return neutral;}
  void poll_link(std::uint64_t){}
  SubmitResult request_neutral(std::uint64_t){return SubmitResult::Busy;}
  SubmitResult try_submit(std::uint32_t token,const Report&){
    if(immediate)e.complete(token,true,now);
    return SubmitResult::Accepted;
  }
};
int main(){
  Config cfg;cfg.lateness_us=500;cfg.watchdog_us=200000;
  Executor executor(cfg,allow);Runtime runtime(executor,12345);Backend backend{executor};
  std::string line;
  while(std::getline(std::cin,line)) {
    std::istringstream in(line);std::string op;std::uint64_t now;in>>op>>now;backend.now=now;
    if(op=="feed") {std::string data;in>>data;for(std::size_t i=0;i<data.size();i+=2)runtime.feed(std::stoul(data.substr(i,2),nullptr,16),now);}
    else if(op=="service")runtime.service(now,backend);
    else if(op=="neutral")backend.neutral=true;
    else if(op=="overflow")runtime.ingress_fault(now);
    else if(op=="busy")backend.ready_=false;
    else if(op=="ready")backend.ready_=true;
    else if(op=="holdtx") {runtime.service(now,backend);continue;}
    else return 2;
    while(runtime.tx_size()) {
      std::cout<<"wire ";
      for(std::size_t i=0;i<runtime.tx_size();++i)std::cout<<std::hex<<std::setfill('0')<<std::setw(2)<<unsigned(runtime.tx_data()[i]);
      std::cout<<std::dec<<'\n';runtime.tx_progress(runtime.tx_size(),now);
    }
    std::cout<<"state "<<executor.armed()<<' '<<int(executor.fault())<<' '<<executor.queued()<<'\n';
  }
}
